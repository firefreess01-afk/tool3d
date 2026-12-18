"""Azimuth refinement of near-axisymmetric bodies by their asymmetric parts (hooks)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from core.axisym_refine import _rot_about, analyze_axisymmetry, refine_azimuth_by_asymmetric_parts
from core.silhouette_qa import project_points_metashape, rasterize_points_silhouette


def _can_with_hook() -> np.ndarray:
    body = trimesh.creation.cylinder(radius=45.0, height=150.0, sections=96)
    hook = trimesh.creation.box((8.0, 6.0, 30.0))
    hook.apply_translation((52.0, 0.0, 70.0))  # sticks out of the rim on one side
    mesh = trimesh.util.concatenate([body, hook])
    pts, _ = trimesh.sample.sample_surface(mesh, 120000, seed=1)
    return np.asarray(pts)


def _look_at(cam: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Metashape camera-to-world: columns x right, y down, z forward."""
    z = target - cam
    z /= np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, cam
    return M


def _make_cameras(tmp: Path, pts: np.ndarray) -> Path:
    sensor = {"width": 2000, "height": 1400, "f": 2400.0, "cx": 0.0, "cy": 0.0}
    cams = []
    for k, az in enumerate(np.arange(0, 360, 30)):
        for el in (0.25, 0.8):
            a = np.radians(az)
            cpos = 420.0 * np.array([np.cos(a) * np.cos(el), np.sin(a) * np.cos(el), np.sin(el)])
            M = _look_at(cpos, np.zeros(3))
            u, v, _ = project_points_metashape(pts, M[:3, :3], M[:3, 3], sensor, scale=1.0)
            sil = rasterize_points_silhouette(u, v, 2000, 1400, dilate_radius=3)
            mp = tmp / f"cam{k}_{el}_mask.png"
            Image.fromarray((sil * 255).astype(np.uint8)).save(mp)
            cams.append(
                {
                    "label": f"cam{k}_{el}",
                    "aligned": True,
                    "enabled": True,
                    "sensor_key": 0,
                    "mask_path": str(mp),
                    "photo_path": None,
                    "transform_c2w": [float(x) for x in M.reshape(-1)],
                }
            )
    path = tmp / "cameras.json"
    path.write_text(json.dumps({"sensors": {"0": sensor}, "cameras": cams}), encoding="utf-8")
    return path


def test_analyze_axisymmetry_detects_cylinder_and_box():
    pts = _can_with_hook()
    a = analyze_axisymmetry(pts)
    assert a["sym_fraction"] > 0.85
    assert abs(abs(a["axis"][2]) - 1.0) < 0.02
    hook_pts = pts[a["asym_mask"]]
    assert len(hook_pts) > 100 and np.median(hook_pts[:, 0]) > 45.0

    box, _ = trimesh.sample.sample_surface(trimesh.creation.box((100.0, 150.0, 60.0)), 120000, seed=2)
    assert analyze_axisymmetry(np.asarray(box))["sym_fraction"] < 0.7


def test_refine_recovers_azimuth_offset(tmp_path):
    pts = _can_with_hook()
    cams = _make_cameras(tmp_path, pts)
    sym = analyze_axisymmetry(pts)
    # True MS->STL is identity; registration off by 15 deg about the axis
    T_wrong = _rot_about(sym["axis"], sym["center"], 15.0)
    T_fix, info = refine_azimuth_by_asymmetric_parts(pts, cams, T_wrong, min_camera_iou=None)
    assert info["applied"], info
    # The corrected transform must be close to identity
    ang = np.degrees(np.arccos(np.clip((np.trace(T_fix[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))
    assert ang < 1.0, (ang, info)


def test_refine_skips_non_axisymmetric(tmp_path):
    box, _ = trimesh.sample.sample_surface(trimesh.creation.box((100.0, 150.0, 60.0)), 60000, seed=2)
    box = np.asarray(box)
    cams = _make_cameras(tmp_path, box)
    T = np.eye(4)
    T_out, info = refine_azimuth_by_asymmetric_parts(box, cams, T, min_camera_iou=None)
    assert not info["applied"] and info["reason"] == "not near-axisymmetric"
    assert np.allclose(T_out, T)
