"""Voting mask hull finds misplaced cameras without any mesh or STL."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from core.camera_consensus import consensus_camera_filter
from core.silhouette_qa import project_points_metashape, rasterize_points_silhouette

SENSOR = {"f": 900.0, "width": 800, "height": 600, "cx": 0.0, "cy": 0.0}


def _box_points(n=40000, size=(120.0, 50.0, 40.0), seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(-0.5, 0.5, (n, 3)) * np.asarray(size)
    # push onto faces -> surface samples of an asymmetric box with a side bump
    ax = rng.integers(0, 3, n)
    p[np.arange(n), ax] = np.sign(p[np.arange(n), ax]) * 0.5 * np.asarray(size)[ax]
    bump = rng.uniform(-1, 1, (n // 8, 3)) * [10, 10, 10] + [40, 35, 0]
    return np.vstack([p, bump])


def _look_at(c):
    z = -c / np.linalg.norm(c)
    x = np.cross([0.0, 0.0, 1.0], z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, :3] = np.stack([x, y, z], 1)
    M[:3, 3] = c
    return M


def _rotz(deg):
    a = np.deg2rad(deg)
    R = np.eye(4)
    R[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return R


def test_consensus_flags_misplaced_cameras(tmp_path):
    pts = _box_points()
    cams, misplaced = [], {"C03", "C08", "C13"}
    for i in range(16):
        az = np.deg2rad(360.0 * i / 16)
        el = np.deg2rad(25.0 if i % 2 else -10.0)
        c = 420.0 * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
        M = _look_at(c)
        u, v, _ = project_points_metashape(pts, M[:3, :3], M[:3, 3], SENSOR)
        sil = rasterize_points_silhouette(u, v, 800, 600, dilate_radius=3)
        lbl = f"C{i:02d}"
        mp = tmp_path / f"{lbl}_mask.png"
        Image.fromarray((sil * 255).astype(np.uint8)).save(mp)
        if lbl in misplaced:  # Metashape put this photo 70 deg around the object: mask no longer fits
            M = _rotz(70.0) @ M
        cams.append({"label": lbl, "aligned": True, "enabled": True, "sensor_key": "0",
                     "transform_c2w": M.tolist(), "mask_path": str(mp)})
    cj = tmp_path / "cameras.json"
    cj.write_text(json.dumps({"sensors": {"0": SENSOR}, "cameras": cams}), encoding="utf-8")

    res = consensus_camera_filter(cj, pts, render_scale=0.25)
    assert set(res["bad"]) == misplaced
    assert len(res["good"]) == 13


def test_consensus_keeps_all_when_consistent(tmp_path):
    pts = _box_points(seed=1)
    cams = []
    for i in range(10):
        az = np.deg2rad(36.0 * i)
        c = 400.0 * np.array([np.cos(az) * 0.9, np.sin(az) * 0.9, 0.43])
        M = _look_at(c)
        u, v, _ = project_points_metashape(pts, M[:3, :3], M[:3, 3], SENSOR)
        sil = rasterize_points_silhouette(u, v, 800, 600, dilate_radius=3)
        mp = Path(tmp_path) / f"K{i}_mask.png"
        Image.fromarray((sil * 255).astype(np.uint8)).save(mp)
        cams.append({"label": f"K{i}", "aligned": True, "enabled": True, "sensor_key": "0",
                     "transform_c2w": M.tolist(), "mask_path": str(mp)})
    cj = tmp_path / "cameras.json"
    cj.write_text(json.dumps({"sensors": {"0": SENSOR}, "cameras": cams}), encoding="utf-8")
    res = consensus_camera_filter(cj, pts, render_scale=0.25)
    assert res["bad"] == []
