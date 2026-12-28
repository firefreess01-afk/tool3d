"""Outline registration on a synthetic thin rod with a flat, bent end: known cameras, known answer."""
import json

import numpy as np
import pytest

o3d = pytest.importorskip("open3d")
from PIL import Image  # noqa: E402

from core import outline_register as orr  # noqa: E402
from core.raycast_camera import MeshRaycaster  # noqa: E402

SENSOR = {"width": 1200, "height": 800, "f": 1300.0, "cx": 0.0, "cy": 0.0}


def _rod():
    """100 mm rod, 3 mm thick, with a paddle off centre and one bent end: no symmetry left."""
    parts = [((100, 3, 2.6), (0, 0, 0)), ((16, 9, 1.4), (18, 0, 0)), ((6, 3, 3), (47, 0, 3))]
    m = o3d.geometry.TriangleMesh()
    for size, at in parts:
        b = o3d.geometry.TriangleMesh.create_box(*size)
        b.translate(np.array(at) - np.array(size) / 2)
        m += b
    return m.subdivide_midpoint(2)


def _scene(tmp_path):
    from scipy.spatial.transform import Rotation

    m = _rod()
    o3d.io.write_triangle_mesh(str(tmp_path / "rod.stl"), m.compute_triangle_normals())
    V, F = np.asarray(m.vertices), np.asarray(m.triangles)
    rc = MeshRaycaster()
    rc.add_mesh(V, F)
    G = np.eye(4)  # STL -> photo world: other scale, turned and moved
    G[:3, :3] = 0.02 * Rotation.from_euler("xyz", [0, 0, 40], degrees=True).as_matrix()
    G[:3, 3] = [0.3, -0.2, 1.0]
    (tmp_path / "mask").mkdir()
    cams = []
    for i in range(12):
        a, e = np.radians(30 * i), np.radians(35 if i % 2 else 60)
        c = 150 * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
        z = -c / np.linalg.norm(c)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z], 1)
        hit = rc.render_camera(R, c, SENSOR, 1.0)["geometry_ids"] >= 0
        Image.fromarray((hit * 255).astype(np.uint8)).save(tmp_path / "mask" / f"p{i}_mask.png")
        M = np.eye(4)
        M[:3, :3] = G[:3, :3] / 0.02 @ R
        M[:3, 3] = G[:3, :3] @ c + G[:3, 3]
        cams.append({"label": f"p{i}", "enabled": True, "aligned": True, "sensor_key": 0, "transform_c2w": M.ravel().tolist()})
    (tmp_path / "cameras.json").write_text(json.dumps({"sensors": {"0": SENSOR}, "cameras": cams}))
    near = V[:: max(1, len(V) // 60)] @ G[:3, :3].T + G[:3, 3]
    return V, G, near


def test_rod_is_found_from_masks_alone(tmp_path):
    V, G, near = _scene(tmp_path)
    T, info = orr.register_stl_by_outline(tmp_path / "rod.stl", tmp_path / "cameras.json", tmp_path / "mask", near)
    D = T @ G
    off = np.linalg.norm(V @ D[:3, :3].T + D[:3, 3] - V, axis=1)
    assert off.max() < 0.6, info
    assert np.median(list(info["camera_iou"].values())) > 0.9


def test_failed_joint_pose_goes_on_pose_by_pose_and_off_still_raises(tmp_path, monkeypatch):
    import core.registration as reg

    def broken(**kw):
        raise IndexError("list index out of range")

    monkeypatch.setattr(reg, "register_stl_to_tie_points", broken)
    monkeypatch.setattr(orr, "register_pose_by_outline", lambda *a: {"mode": "outline"})
    args = (tmp_path / "a.stl", tmp_path / "t.ply", tmp_path / "c.json", tmp_path)
    joint = orr.register_rigid_pose({"joint": True, "masks_dir": tmp_path}, *args, {})
    assert joint["silhouette_audit"]["median_iou"] == 0.0 and (tmp_path / "T_ms_to_stl.npy").is_file()
    with pytest.raises(IndexError):
        orr.register_rigid_pose({"pose_id": "pose_1", "masks_dir": tmp_path}, *args, {})
    on = {"multiface": {"rigid_outline_register": "fallback"}}
    assert orr.register_rigid_pose({"pose_id": "pose_1", "masks_dir": tmp_path}, *args, on)["mode"] == "outline"
