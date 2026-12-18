"""thin-2sided: in-plane search must undo a large scale/offset error (1726D: STL 8% too big on face A)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from core.multiface_registration import refine_thin_pose_by_silhouette_chamfer
from core.registration import decompose_similarity
from core.silhouette_qa import project_points_metashape, rasterize_points_silhouette
from tests.test_multiface_modes import _make_lookat_c2w


def _setup(tmp_path: Path):
    sheet = trimesh.creation.box(extents=[260.0, 290.0, 3.0])
    pts, _ = trimesh.sample.sample_surface(sheet, 30000, seed=3)
    pts = np.asarray(pts, dtype=np.float64)

    sensor = {"key": 0, "width": 1000, "height": 800, "f": 900.0, "cx": 0.0, "cy": 0.0}
    eyes = [np.array([0.0, 0.0, 600.0]), np.array([150.0, 60.0, 560.0]), np.array([-150.0, -60.0, 560.0]),
            np.array([60.0, -150.0, 560.0])]
    T_true = np.eye(4)
    T_true[:3, :3] = 100.0 * Rotation.from_euler("xyz", [10.0, -15.0, 40.0], degrees=True).as_matrix()
    T_true[:3, 3] = [5.0, -3.0, 8.0]
    s_inv, R_inv, t_inv = decompose_similarity(np.linalg.inv(T_true))

    cams = []
    for i, eye in enumerate(eyes):
        M = _make_lookat_c2w(eye, np.zeros(3), np.array([0.0, 1.0, 0.0]))
        u, v, _ = project_points_metashape(pts, M[:3, :3], M[:3, 3], sensor)
        m_path = tmp_path / f"c{i}_mask.png"
        sil = rasterize_points_silhouette(u, v, sensor["width"], sensor["height"], dilate_radius=2)
        Image.fromarray(sil.astype(np.uint8) * 255, mode="L").save(m_path)
        M_ms = np.eye(4)
        M_ms[:3, :3] = R_inv @ M[:3, :3]
        M_ms[:3, 3] = s_inv * (R_inv @ M[:3, 3]) + t_inv
        cams.append({"key": i, "label": f"c{i}", "enabled": True, "aligned": True, "sensor_key": 0,
                     "mask_path": str(m_path), "transform_c2w": M_ms.flatten().tolist()})
    cj = tmp_path / "cameras.json"
    cj.write_text(json.dumps({"sensors": {"0": sensor}, "cameras": cams}), encoding="utf-8")
    return pts, cj, T_true


def test_inplane_search_fixes_scale_and_offset(tmp_path: Path) -> None:
    pts, cj, T_true = _setup(tmp_path)
    # In-plane error like 1726D face A: 8% scale, 10 mm shift, 3 deg spin about the sheet normal
    D = np.eye(4)
    D[:3, :3] = 1.08 * Rotation.from_euler("z", 3.0, degrees=True).as_matrix()
    D[:3, 3] = [7.0, -7.0, 0.0]
    T_bad = D @ T_true

    _, info = refine_thin_pose_by_silhouette_chamfer(pts, cj, T_bad, max_views=4, render_scale=0.3, max_evals=160)
    assert info["iou_before"] < 0.90
    assert info["iou_after"] >= 0.96, info
    assert abs(info["inplane_scale_pct"]) > 3.0


def test_inplane_search_fixes_quarter_turn(tmp_path: Path) -> None:
    """Near-square sheet registered 90 deg off (1726D r2 face B) must be turned back."""
    pts, cj, T_true = _setup(tmp_path)
    D = np.eye(4)
    D[:3, :3] = 1.05 * Rotation.from_euler("z", 92.0, degrees=True).as_matrix()
    D[:3, 3] = [3.0, 2.0, 0.0]
    _, info = refine_thin_pose_by_silhouette_chamfer(pts, cj, D @ T_true, max_views=4, render_scale=0.3, max_evals=160)
    assert info["iou_after"] >= 0.96, info
    assert abs(abs(info["inplane_spin_deg"]) - 90.0) < 10.0 or abs(abs(info["inplane_spin_deg"]) - 270.0) < 10.0, info
