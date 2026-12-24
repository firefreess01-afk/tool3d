"""Garment on a mannequin: upright frame from EXIF orientation, stand pole cut, pole masked out."""

import json

import numpy as np
import open3d as o3d
import pytest
from PIL import Image

from core.artifact_presets import get_preset
from core.mannequin_frame import cut_stand_pole, find_stand_pole, mask_out_pole, upright_axes


def _rot(axis, deg):
    a = np.radians(deg)
    x = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _cameras(tmp_path, W, n=12, portrait=True, arc=360):
    """Level ring at two pitches around the origin; W = world(+Z up) -> chunk rotation."""
    cams, orient = [], {}
    for i in range(n):
        a = np.radians(arc * i / n)
        c = np.array([np.sin(a), -np.cos(a), 0.4 if i % 2 else -0.4]) * 5
        z = -c / np.linalg.norm(c)
        right = np.cross(z, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(z, right)
        # orientation 8: raw x points up in the room, raw y (down) points right
        R = np.column_stack([-down, right, z]) if portrait else np.column_stack([right, down, z])
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = W @ R, W @ c
        cams.append({"label": f"c{i}", "aligned": True, "sensor_key": 0, "photo_path": "x.jpg",
                     "transform_c2w": M.ravel().tolist()})
        orient[f"c{i}"] = 8 if portrait else 1
    p = tmp_path / "cameras.json"
    p.write_text(json.dumps({"sensors": {"0": {"width": 300, "height": 200, "f": 250.0}}, "cameras": cams}))
    return p, orient


def _mannequin(pole=True):
    def cyl(r, h, xyz):
        return o3d.geometry.TriangleMesh.create_cylinder(r, h, 40, 120).translate(xyz)

    m = cyl(0.25, 1.0, (0, 0, 0.5))
    for k in range(3):  # "fingers": thin but short
        m += cyl(0.012, 0.05, (0.40 + 0.03 * k, 0, 0.2))
    m += cyl(0.08, 0.3, (0.43, 0, 0.375))
    if pole:
        m += cyl(0.014, 0.25, (0.1, 0, -0.125))
    return m


@pytest.mark.parametrize("portrait", [True, False])
def test_upright_from_camera_roll(tmp_path, portrait):
    W = _rot([1, 2, 0.5], 130)
    p, orient = _cameras(tmp_path, W, portrait=portrait)
    R = upright_axes(p, np.zeros(3), orient)
    assert np.allclose(R[2], W @ [0, 0, 1], atol=1e-6)
    assert np.allclose(R[1], W @ [0, 1, 0], atol=1e-6)  # first photo on the -Y side
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_upright_undetermined_from_one_side(tmp_path):
    p, orient = _cameras(tmp_path, np.eye(3), arc=8)
    assert upright_axes(p, np.zeros(3), orient) is None


def test_pole_found_and_fingers_kept():
    o3d.utility.random.seed(0)
    pts = np.asarray(_mannequin().sample_points_uniformly(400000).points)
    pole = find_stand_pole(pts)
    assert pole is not None and abs(pole["z_cut"]) < 0.02 and pole["offset"][0] == pytest.approx(0.1, abs=0.01)
    assert find_stand_pole(np.asarray(_mannequin(pole=False).sample_points_uniformly(400000).points)) is None


def test_cut_removes_only_the_pole():
    W = _rot([1, 0, 0], 180)
    m = _mannequin()
    m.rotate(W, center=(0, 0, 0))
    v_body = np.asarray(m.vertices)
    m2, info = cut_stand_pole(m, W.T)
    q = np.asarray(m2.vertices) @ W
    assert info["faces_removed"] > 0
    assert q[:, 2].min() > -0.02 and q[:, 2].max() == pytest.approx((v_body @ W)[:, 2].max())


def test_pole_blacked_out_in_masks(tmp_path):
    p, _ = _cameras(tmp_path, np.eye(3), portrait=False)
    md = tmp_path / "m"
    md.mkdir()
    Image.new("L", (300, 200), 255).save(md / "c0_mask.png")
    pole = {"slope": [0, 0], "offset": [0, 0], "z_cut": 0.0, "z_low": -0.5, "width": 0.1, "length": 0.5, "R": np.eye(3).tolist()}
    assert mask_out_pole(md, p, pole) == 1
    a = np.asarray(Image.open(md / "c0_mask.png"))
    assert a[-1, 150] == 0 and a[0, 150] == 255 and (a == 0).mean() < 0.1


def test_pole_mask_ignores_lens_fold_back(tmp_path):
    """Pole points far outside the frame must not come back into the photo through k1."""
    p, _ = _cameras(tmp_path, np.eye(3), portrait=False)
    d = json.loads(p.read_text())
    d["sensors"]["0"].update(k1=-0.6)
    p.write_text(json.dumps(d))
    md = tmp_path / "m"
    md.mkdir()
    Image.new("L", (300, 200), 255).save(md / "c0_mask.png")
    pole = {"slope": [0, 0], "offset": [0, 0], "z_cut": -0.5, "z_low": -1.0, "width": 0.1, "length": 2.0, "R": np.eye(3).tolist()}
    mask_out_pole(md, p, pole)
    a = np.asarray(Image.open(md / "c0_mask.png"))
    assert a[:100].min() == 255 and a[-1, 150] == 0


def test_end_caps_flattened_cloth_untouched():
    from core.mannequin_frame import flatten_end_caps

    rng = np.random.default_rng(0)
    m = o3d.geometry.TriangleMesh.create_cylinder(0.12, 1.0, 120, 100).subdivide_midpoint(1)
    n = 120
    g = np.stack(np.meshgrid(np.linspace(-0.12, 0.12, n), np.linspace(-0.12, 0.12, n)), -1).reshape(-1, 2)
    i = np.arange(n * n).reshape(n, n)
    f = np.vstack([np.stack([i[:-1, :-1], i[1:, :-1], i[:-1, 1:]], -1).reshape(-1, 3), np.stack([i[1:, 1:], i[:-1, 1:], i[1:, :-1]], -1).reshape(-1, 3)])
    f = f[(np.linalg.norm(g[f], axis=2) < 0.12).all(1)]
    z = -0.55 + rng.uniform(-0.002, 0.002, len(g))  # lumpy disc facing down
    disc = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.c_[g, z]), o3d.utility.Vector3iVector(f))
    disc.remove_unreferenced_vertices()
    k = len(m.vertices)
    m += disc
    before = np.asarray(m.vertices).copy()
    assert flatten_end_caps(m, np.eye(3)) >= 1
    after = np.asarray(m.vertices)
    assert after[k:, 2].std() < 0.2 * before[k:, 2].std()
    side = np.abs(before[:k, 2]) < 0.4
    assert np.allclose(after[:k][side], before[:k][side])


def test_presets_enable_mannequin_steps():
    for pid in ("mannequin", "mannequin-hard"):
        mf = get_preset(pid)["config"]["multiface"]
        assert mf["photo_only_rigid_mannequin"]
        assert get_preset(pid)["config"]["metashape"]["web_glb_specular"] == 0.0
